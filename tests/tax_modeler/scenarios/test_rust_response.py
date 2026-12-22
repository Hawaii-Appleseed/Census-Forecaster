"""The Rust behavioural response (``packages/units_rs``, ``rust/response_core.rs``) gives ``apply_behavioral_response``
and ``score_with_response`` the same frame, diagnostics and totals as Python, exactly.

"Exactly" is the same bytes in every float column (NaN aside, which compares equal; the sign of a zero is compared on
arm64, where numpy fixes it), the same columns in the same order with the same dtypes, and the same diagnostics and
revenue figures. The comparison is made on a hand-built population that reaches every tier (ETI in the top brackets,
the migration tiers, realization, a PTE election), on generated frames with NaN, infinities and signed zeros, through
``score_with_response`` with one extraction reused (``arrays_out``), and through ``act24_delta_sdr``'s replicate sums.
The full calibrated population, every year and scenario, is compared by the script in the PR description (240
combinations), not here.

Without the ``units_rs`` extension this file is not collected, unless ``CF_REQUIRE_RUST=1``
(``tests/tax_modeler/conftest.py``).
"""
from __future__ import annotations

import dataclasses
import os
import platform

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from tax_modeler.calibration.act24_calibration import RATIO_COLS
from tax_modeler.config.tax_system_config import TaxCalculator, TaxSystemRegistry
from tax_modeler.liability import rust_taxcalc
from tax_modeler.scenarios.behavioral_response import (
    BehavioralParams,
    apply_behavioral_response,
    score_with_response,
    top_rate_path,
)
from tax_modeler.uncertainty.revenue import act24_delta_sdr

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

ARM64 = platform.machine() in ("arm64", "aarch64")
N_EXAMPLES = int(os.environ.get("CF_FUZZ_EXAMPLES", "150"))
STATUSES = ("single", "married_filing_jointly", "married_filing_separately", "head_of_household", "qualifying_widow")


@pytest.fixture(scope="module")
def calc():
    return TaxCalculator()


def act46(year=2027):
    return TaxSystemRegistry.get_act46_system(year)


def bill(year=2027, cd="2"):
    return getattr(TaxSystemRegistry, f"get_sb3125_cd{cd}_system")(year)


def statutory(cfg, rate=None):
    """``cfg`` with the statutory alternative tax; ``rate`` is the gains rate in percent where it should differ."""
    cfg = dataclasses.replace(cfg, cg_alt_tax="statute")
    return cfg if rate is None else dataclasses.replace(cfg, capital_gains_rate_pct=rate)


def population(n=900, seed=11, *, cg=True, itemized=True, exemptions=True):
    """Units from $0 to $30M in every status, with gains shares, itemized deductions and the replicate columns."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "filing_status": rng.choice(STATUSES, n),
        "income": np.round(np.exp(rng.uniform(8, 17.2, n)), 2),
        "num_dependents": rng.choice([0, 0, 1, 2, 3], n).astype(float),
        "weight": rng.uniform(1, 400, n),
    })
    # the tiers' edges: $500K, $750K, $1M and the bracket floors themselves, and a few zeros and negatives
    df.loc[::9, "income"] = rng.choice([0.0, -50.0, 349_999.0, 350_000.0, 500_000.0, 750_000.0, 1e6, 1e6 + 0.01,
                                        999_999.99, 2.5e6], len(df[::9]))
    if exemptions:
        df["num_exemptions"] = 1.0 + (df["filing_status"] == "married_filing_jointly") + df["num_dependents"]
    if itemized:
        df["hi_itemized_deduction"] = np.round(df["income"].clip(lower=0) * rng.uniform(0, 0.3, n), 2)
    if cg:
        df["synthetic_cg_share"] = rng.choice([0.0, 0.0, 0.05, 0.4, 0.9, 1.0], n)
        df.loc[::13, "synthetic_cg_share"] = np.nan
    df["is_synthetic_ultra_high"] = df["income"] > 5e6
    df["agi"] = df["income"]
    for col in RATIO_COLS[:6]:
        df[col] = np.where(df["is_synthetic_ultra_high"], np.nan, rng.uniform(0.7, 1.3, n)).astype("float32")
    return df


def assert_frames_same(a, b, where=""):
    assert list(a.columns) == list(b.columns), f"{where}: columns {list(a.columns)} vs {list(b.columns)}"
    for c in a.columns:
        x, y = a[c], b[c]
        assert x.dtype == y.dtype, f"{where}: {c} dtype {x.dtype} vs {y.dtype}"
        if x.dtype.kind == "f":
            xv, yv = x.to_numpy(), y.to_numpy()
            same = (xv == yv) | (np.isnan(xv) & np.isnan(yv))
            assert same.all(), f"{where}: {c} differs on {np.flatnonzero(~same)[:5]}: {xv[~same][:3]} vs {yv[~same][:3]}"
            if ARM64:
                ok = ~np.isnan(xv)
                assert xv[ok].tobytes() == yv[ok].tobytes(), f"{where}: {c} zero sign"
        else:
            assert x.equals(y), f"{where}: {c}"


def assert_diag_same(d1, d2, where=""):
    assert list(d1) == list(d2), where
    for k in d1:
        assert np.float64(d1[k]).tobytes() == np.float64(d2[k]).tobytes() or (
            np.isnan(d1[k]) and np.isnan(d2[k])), f"{where}: {k} {d1[k]!r} vs {d2[k]!r}"


def run(fn):
    try:
        return fn()
    except Exception as e:
        return e


def both(monkeypatch, calc, df, params, *, baseline_cfg, scenario_cfg, target_year=2027, **kw):
    """``(python, rust)`` results of ``apply_behavioral_response`` or the two exceptions."""
    def go(engine):
        monkeypatch.setenv("CF_TAX_ENGINE", engine)
        return run(lambda: apply_behavioral_response(
            df, params, target_year=target_year, baseline_cfg=baseline_cfg, scenario_cfg=scenario_cfg,
            calculator=calc, **kw))
    return go("python"), go("rust")


def assert_same(py, rs, where=""):
    if isinstance(py, Exception) or isinstance(rs, Exception):
        assert isinstance(py, Exception) and isinstance(rs, Exception), f"{where}: python {py!r}, rust {rs!r}"
        assert (type(py), str(py)) == (type(rs), str(rs)), where
        return
    assert_frames_same(py[0], rs[0], where)
    assert_diag_same(py[1], rs[1], where)


# ------------------------------------------------------------------------------------------------------- named

PARAMS = {
    "low": BehavioralParams.low(), "mid": BehavioralParams.mid(), "high": BehavioralParams.high(),
    "static": BehavioralParams.static(),
    "eti-only": BehavioralParams(eti=0.4, migration_elast=0.0, pte_capture=0.0),
    "migration-only": BehavioralParams(eti=0.0, migration_elast=0.01, pte_capture=0.0),
    "realization-only": BehavioralParams(eti=0.0, migration_elast=0.0, pte_capture=0.0, cg_beta=2.0),
    "pte": BehavioralParams(eti=0.4, migration_elast=0.0025, pte_capture=0.5, cg_beta=2.0),
    "pte-only": BehavioralParams(eti=0.0, migration_elast=0.0, pte_capture=1.0),
    # numpy's scalar-power fast paths (sqrt, square, identity) and a generic exponent
    "eti-half": BehavioralParams(eti=0.5, migration_elast=0.0025, pte_capture=0.0, cg_beta=1.0),
    "eti-one": BehavioralParams(eti=1.0, migration_elast=0.0025, pte_capture=0.0),
    "eti-two": BehavioralParams(eti=2.0, migration_elast=0.0025, pte_capture=0.0),
    "eti-odd": BehavioralParams(eti=0.3717, migration_elast=0.0031, pte_capture=0.0, cg_beta=2.6),
}


@pytest.mark.parametrize("name", sorted(PARAMS))
@pytest.mark.parametrize("gains", ["stacked", "same", "up", "down", "to-ordinary"])
@pytest.mark.parametrize("cd,year", [("1", 2027), ("2", 2029)])
def test_named_parameters_on_the_population(monkeypatch, calc, name, gains, cd, year):
    """``gains``: the stacked shortcut; the statute at the same gains rate in both systems (no realization
    response); a higher rate in the bill; a lower one; no cap in the bill (gains at the ordinary rates)."""
    df = population()
    b, s = act46(year), bill(year, cd)
    if gains != "stacked":
        b = statutory(b, 7.25)
        s = statutory(s, {"same": 7.25, "up": 9.0, "down": 5.0, "to-ordinary": None}[gains])
    py, rs = both(monkeypatch, calc, df, PARAMS[name], baseline_cfg=b, scenario_cfg=s, target_year=year)
    assert not isinstance(py, Exception), py
    assert_same(py, rs, f"{name} {cd} {year} gains={gains}")


def test_the_cases_are_live(monkeypatch, calc):
    """The comparison above is not vacuous: each channel moves something on this population."""
    df = population()
    b, s = statutory(act46(2029), 7.25), statutory(bill(2029, "2"), 9.0)
    out, diag = apply_behavioral_response(df, PARAMS["pte"], target_year=2029, baseline_cfg=b, scenario_cfg=s,
                                          calculator=calc)
    assert (out["_eti_factor"] < 1).any() and (out["_migration_factor"] < 1).any()
    assert (out["synthetic_cg_share"].fillna(0) != df["synthetic_cg_share"].fillna(0)).any()
    assert diag["pte_revenue_loss_$M"] > 0 and diag["filers_1m_post_response"] > 0


def test_a_top_rate_path_phases_the_migration(monkeypatch, calc):
    df = population()
    cfgs = (act46, lambda y: bill(y, "2"))
    path = top_rate_path(*cfgs, range(2027, 2032), calc)
    for year in (2027, 2029, 2031):
        py, rs = both(monkeypatch, calc, df, PARAMS["mid"], baseline_cfg=act46(year), scenario_cfg=bill(year, "2"),
                      target_year=year, top_rate_path=path)
        assert_same(py, rs, f"path {year}")


@pytest.mark.parametrize("opts", [dict(cg=False), dict(itemized=False), dict(exemptions=False),
                                  dict(cg=False, itemized=False, exemptions=False)])
def test_missing_optional_columns(monkeypatch, calc, opts):
    py, rs = both(monkeypatch, calc, population(**opts), PARAMS["pte"], baseline_cfg=statutory(act46(), 7.25),
                  scenario_cfg=statutory(bill(), 9.0))
    assert not isinstance(py, Exception), py
    assert_same(py, rs, str(opts))


def test_a_nan_itemized_deduction_raises_the_same_error(monkeypatch, calc):
    df = population()
    df.loc[3, "hi_itemized_deduction"] = np.nan
    py, rs = both(monkeypatch, calc, df, PARAMS["mid"], baseline_cfg=act46(), scenario_cfg=bill())
    assert isinstance(py, ValueError)
    assert_same(py, rs)


def test_an_unknown_filing_status_raises_the_same_error(monkeypatch, calc):
    df = population()
    df.loc[5, "filing_status"] = "widow_of_a_pirate"
    py, rs = both(monkeypatch, calc, df, PARAMS["mid"], baseline_cfg=act46(), scenario_cfg=bill())
    assert isinstance(py, Exception)
    assert_same(py, rs)


def test_a_frame_of_one_row_and_an_empty_frame(monkeypatch, calc):
    for df in (population().iloc[:1], population().iloc[:0]):
        py, rs = both(monkeypatch, calc, df.reset_index(drop=True), PARAMS["pte"],
                      baseline_cfg=statutory(act46(), 7.25), scenario_cfg=statutory(bill(), 9.0))
        assert_same(py, rs, f"{len(df)} rows")


# ------------------------------------------------------------------------------------------------------- generated

def _floats(specials):
    return st.one_of(st.sampled_from(specials), st.floats(allow_nan=False, allow_infinity=False, width=64,
                                                        min_value=-1e9, max_value=1e9))


INCOME = _floats([0.0, -0.0, np.nan, np.inf, -np.inf, 1e15, 349_999.99, 350_000.0, 500_000.0, 750_000.0, 1e6, 1e7,
                  25_000.0, 30_000.0, 100_000.0])
COUNT = st.one_of(st.sampled_from([0.0, 1.0, 2.0, 3.0, 1.5, -1.0, np.nan, np.inf]),
                  st.floats(min_value=0, max_value=12, allow_nan=False))
SHARE = st.sampled_from([0.0, -0.0, 0.1, 0.5, 1.0, 1.7, np.nan, -0.2])
WEIGHT = st.one_of(st.sampled_from([0.0, np.nan, 1.0, 1e-300]), st.floats(0, 1e4, allow_nan=False))


@st.composite
def frames(draw):
    n = draw(st.integers(1, 30))
    col = lambda s: draw(st.lists(s, min_size=n, max_size=n))   # noqa: E731
    df = pd.DataFrame({"filing_status": col(st.sampled_from(STATUSES)), "income": col(INCOME),
                       "num_dependents": col(COUNT), "weight": col(WEIGHT)})
    if draw(st.booleans()):
        df["num_exemptions"] = col(COUNT)
    if draw(st.booleans()):
        df["hi_itemized_deduction"] = col(st.one_of(st.sampled_from([0.0, -0.0, 1e5, 1e12, -5.0]),
                                                    st.floats(0, 1e6, allow_nan=False)))
    if draw(st.booleans()):
        df["synthetic_cg_share"] = col(SHARE)
    return df


GEN_PARAMS = [PARAMS[k] for k in ("mid", "high", "pte", "pte-only", "eti-half", "eti-odd", "realization-only")]


@settings(max_examples=N_EXAMPLES, deadline=None, suppress_health_check=list(HealthCheck))
@given(df=frames(), pick=st.integers(0, len(GEN_PARAMS) - 1), gains=st.sampled_from(["stacked", "up", "to-ordinary"]))
def test_generated_units(monkeypatch, calc, df, pick, gains):
    b, s = act46(2029), bill(2029)
    if gains != "stacked":
        b, s = statutory(b, 7.25), statutory(s, {"up": 9.0, "to-ordinary": None}[gains])
    with monkeypatch.context() as m:
        py, rs = both(m, calc, df, GEN_PARAMS[pick], baseline_cfg=b, scenario_cfg=s, target_year=2029)
    assert_same(py, rs)


# ------------------------------------------------------------------------------------------------------- scoring

def test_score_with_response_reuses_one_extraction(monkeypatch, calc):
    df = population()
    b, s = statutory(act46(2028), 7.25), statutory(bill(2028), 9.0)
    res = {}
    for engine in ("python", "rust"):
        monkeypatch.setenv("CF_TAX_ENGINE", engine)
        ao = {}
        res[engine] = (*score_with_response(df, PARAMS["pte"], target_year=2028, baseline_cfg=b, scenario_cfg=s,
                                            calculator=calc, arrays_out=ao), ao)
    (r1, a1, d1, ao1), (r2, a2, d2, ao2) = res["python"], res["rust"]
    assert ao1 == {"pre": None, "adjusted": None}
    assert list(r1) == list(r2) and all(np.float64(r1[k]).tobytes() == np.float64(r2[k]).tobytes() for k in r1)
    assert_frames_same(a1, a2)
    assert_diag_same(d1, d2)
    # the responded population's arrays, derived from the original's, are what a fresh extraction gives
    fresh = rust_taxcalc.extract(a2)
    for f in dataclasses.fields(fresh):
        x, y = getattr(ao2["adjusted"], f.name), getattr(fresh, f.name)
        if f.name == "frame":
            assert x is a2
        elif f.name in ("status_names",):
            assert x == y
        elif x is None or y is None:
            assert x is None and y is None, f.name
        else:
            assert np.array_equal(np.asarray(x).view(np.uint8) if np.asarray(x).dtype.kind == "f" else x,
                                  np.asarray(y).view(np.uint8) if np.asarray(y).dtype.kind == "f" else y), f.name


def test_responded_arrays_with_the_care_credits_inputs(monkeypatch, calc):
    """A frame that carries the filers' wages (the care credit's earnings limit comes from them): the response
    changes none of those columns, so the derived arrays still equal a fresh extraction."""
    df = population()
    df["earned_income"] = df["income"].clip(lower=0) * 0.8
    df["primary_wagp"] = df["earned_income"] * 0.6
    df["secondary_wagp"] = df["earned_income"] * 0.4
    df["num_children_under_13"] = np.minimum(df["num_dependents"], 2.0)
    monkeypatch.setenv("CF_TAX_ENGINE", "rust")
    ao = {}
    _, adj, _ = score_with_response(df, PARAMS["mid"], target_year=2029, baseline_cfg=act46(2029),
                                    scenario_cfg=bill(2029), calculator=calc, arrays_out=ao)
    fresh = rust_taxcalc.extract(adj)
    for name in ("incomes", "cg_share", "care_children", "care_earned", "renter_ex", "itemized", "num_exemptions",
                 "status_codes", "deps"):
        assert np.array_equal(getattr(ao["adjusted"], name), getattr(fresh, name), equal_nan=True), name


def test_act24_delta_sdr_with_the_reused_arrays(monkeypatch, calc):
    df = population()
    b, s = statutory(act46(2029), 7.25), statutory(bill(2029), 9.0)
    out = {}
    for engine in ("python", "rust"):
        monkeypatch.setenv("CF_TAX_ENGINE", engine)
        ao = {}
        _, adj, diag = score_with_response(df, PARAMS["mid"], target_year=2029, baseline_cfg=b, scenario_cfg=s,
                                           calculator=calc, arrays_out=ao)
        out[engine] = act24_delta_sdr(df, adj, baseline_cfg=b, scenario_cfg=s, calculator=calc,
                                      pte_loss_m=diag["pte_revenue_loss_$M"], pre_arrays=ao["pre"],
                                      adjusted_arrays=ao["adjusted"])
    (t1, c1), (t2, c2) = out["python"], out["rust"]
    assert list(t1) == list(t2) and list(c1) == list(c2)
    for k in t1:
        assert np.array_equal(t1[k], t2[k]), k
    for lab in c1:
        for k in c1[lab]:
            assert np.array_equal(c1[lab][k], c2[lab][k]), (lab, k)


# ------------------------------------------------------------------------------------------------------- switch

def test_the_switch_picks_the_kernel(monkeypatch, calc):
    import units_rs

    calls = []
    real = units_rs.apply_response
    monkeypatch.setattr(units_rs, "apply_response", lambda *a: calls.append(1) or real(*a))
    df = population(200)
    kw = dict(target_year=2027, baseline_cfg=act46(), scenario_cfg=bill(), calculator=calc)
    monkeypatch.setenv("CF_TAX_ENGINE", "python")
    apply_behavioral_response(df, PARAMS["mid"], **kw)
    assert not calls
    monkeypatch.setenv("CF_TAX_ENGINE", "rust")
    apply_behavioral_response(df, PARAMS["mid"], **kw)
    assert calls == [1]
    monkeypatch.delenv("CF_TAX_ENGINE")
    apply_behavioral_response(df, PARAMS["mid"], **kw)
    assert calls == [1, 1]


def test_non_string_statuses_stay_on_python(monkeypatch, calc):
    df = population(50)
    df["filing_status"] = df["filing_status"].astype(object)
    df.loc[0, "filing_status"] = None
    py, rs = both(monkeypatch, calc, df, PARAMS["mid"], baseline_cfg=act46(), scenario_cfg=bill())
    assert_same(py, rs)
