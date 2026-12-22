"""The Rust tax kernel (``packages/units_rs``, ``rust/taxcalc.rs``) gives ``TaxCalculator.unit_liabilities``' arrays, exactly.

"Exactly" is the same bytes in every output array (before credits, credits, child care, net), NaN included. The one
thing not pinned is the sign of a zero: numpy's ``maximum``/``minimum`` choose it by CPU (arm64 prefers +0 for maximum
and -0 for minimum, x86 goes by operand order), so a zero compares equal to either sign everywhere except on arm64,
where the sign is compared too.

Checked on a hand-built fixture (every status, both capital-gains modes, each credit scenario), on generated units
(hypothesis: NaN, infinities, signed zeros, fractional counts, optional columns), on the full projected population
for every registry system and every ``reforms/*.yaml`` system (where ``data/artifacts`` has the calibrated base), and
on the simulator's golden households. The switch and its fallbacks are at the bottom. ``CF_FUZZ_EXAMPLES`` sets the
number of generated frames (default 150).

Without the ``units_rs`` extension this file is not collected, unless ``CF_REQUIRE_RUST=1`` (``tests/tax_modeler/conftest.py``).
"""
from __future__ import annotations

import dataclasses
import glob
import logging
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from tax_modeler.config.tax_system_config import TaxCalculator, TaxSystemConfig, TaxSystemRegistry
from tax_modeler.liability import rust_taxcalc
from tax_modeler.reform.reform import Reform
from tax_modeler.scenarios.registry import list_scenarios

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")   # NaN and infinity in, as numpy says

REPO = Path(__file__).resolve().parents[2]
N_EXAMPLES = int(os.environ.get("CF_FUZZ_EXAMPLES", "150"))
ARM64 = platform.machine() in ("arm64", "aarch64")
STATUSES = ("single", "married_filing_jointly", "married_filing_separately", "head_of_household", "qualifying_widow")
OUT = ("before_credits", "credits", "child_care", "net")


@pytest.fixture(scope="module")
def calc():
    return TaxCalculator()


def both(calc, frame, cfg, arrays=None):
    """``(python, rust)`` outputs for ``frame`` under ``cfg``, or the two exceptions."""
    def run(fn):
        try:
            return fn()
        except Exception as e:
            return e
    py = run(lambda: calc._unit_liabilities_python(frame, cfg))
    rs = run(lambda: calc.unit_liabilities(frame, cfg, arrays=arrays or rust_taxcalc.extract(frame)))
    return py, rs


def assert_same(py, rs, where=""):
    if isinstance(py, Exception) or isinstance(rs, Exception):
        assert isinstance(py, Exception) and isinstance(rs, Exception), f"{where}: python {py!r}, rust {rs!r}"
        assert (type(py), str(py)) == (type(rs), str(rs)), where
        return
    assert list(py) == list(rs) == list(OUT)
    for k in OUT:
        a, b = np.asarray(py[k]), np.asarray(rs[k])
        assert a.dtype == b.dtype == np.float64 and a.shape == b.shape, f"{where}: {k} dtype/shape"
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        assert same.all(), f"{where}: {k} differs on {np.flatnonzero(~same)[:5]}: {a[~same][:3]} vs {b[~same][:3]}"
        if ARM64:
            assert np.array_equal(a.view(np.uint64), b.view(np.uint64)), f"{where}: {k} differs in a zero's sign"


# ------------------------------------------------------------------------------------------------------- systems

def registry_systems(years=(2027, 2029)):
    out = []
    for s in list_scenarios():
        for y in years:
            if s.supports_year(y):
                out.append(pytest.param(s.slug, y, id=f"{s.slug}-{y}"))
    return out


def make_system(slug, year):
    return next(s for s in list_scenarios() if s.slug == slug).system_for(year)


def custom_systems():
    """Systems no registry entry has: the statutory capital-gains tax at several rates (and none), inline
    schedules, an odd exemption, a credit scenario on a year whose care limit differs."""
    base = TaxSystemRegistry.get_act46_system(2027)
    out = {f"statute-{r}": dataclasses.replace(base, cg_alt_tax="statute", capital_gains_rate_pct=r)
           for r in (None, 0.0, 3.0, 7.25, 9.0, 14.0, 25.0)}
    out["exemption"] = dataclasses.replace(base, personal_exemption=1234.5)
    out["scenario-2029"] = dataclasses.replace(TaxSystemRegistry.get_sb3125_cd2_system(2029), credit_scenario="hb2306_hd1")
    sched = ((0.0, 1.0), (10_000.0, 2.5), (20_000.0, 0.5), (50_000.0, 6.0), (400_000.0, 12.0))   # a falling rate
    out["inline"] = TaxSystemConfig(
        name="inline", year=2027, bracket_year=2027, standard_deduction_year=2027, personal_exemption=1000.0,
        brackets={s: sched for s in ("Single_Married_Separate", "Head_of_Household", "Joint_Surviving_Spouse")},
        standard_deductions={"Single_Married_Separate": 4000.0, "Head_of_Household": 5000.0,
                             "Joint_Surviving_Spouse": 8000.0},
        cg_alt_tax="statute", capital_gains_rate_pct=4.0)
    return out


CUSTOM = custom_systems()


# ------------------------------------------------------------------------------------------------------- fixture

def fixture_frame(n=600, seed=7, *, care=True, rent=True, itemized=True, cg=True, exemptions=True):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "filing_status": rng.choice(STATUSES, n),
        "income": np.round(np.exp(rng.uniform(5, 15.5, n)), 2) * rng.choice([1, 1, 1, -0.1], n),
        "num_dependents": rng.choice([0, 0, 1, 2, 3, 5], n).astype(float),
        "weight": rng.uniform(1, 400, n),
    })
    df.loc[::7, "income"] = rng.choice([0.0, 25_000.0, 30_000.0, 50_000.0, 100_000.0, 300_000.0, 1e6], len(df[::7]))
    if exemptions:
        df["num_exemptions"] = 1.0 + (df["filing_status"] == "married_filing_jointly") + df["num_dependents"]
    if itemized:
        df["hi_itemized_deduction"] = np.round(df["income"].clip(lower=0) * rng.uniform(0, 0.3, n), 2)
    if cg:
        df["synthetic_cg_share"] = rng.choice([0.0, 0.0, 0.05, 0.4, 0.9, 1.0], n)
        df.loc[::11, "synthetic_cg_share"] = np.nan
    if care:
        df["num_children_under_13"] = np.minimum(df["num_dependents"], rng.choice([0, 1, 2, 3], n))
        df["care_earned"] = rng.choice([0.0, 4_000.0, 20_000.0, 90_000.0, np.inf], n)
    if rent:
        df["tenure"] = rng.choice(["renter", "owner"], n)
        df["annual_rent"] = rng.choice([0.0, 800.0, 1_001.0, 18_000.0], n)
        df["primary_agep"] = rng.choice([30.0, 64.0, 65.0, 80.0], n)
        df["secondary_agep"] = rng.choice([np.nan, 40.0, 65.0], n)
    return df


@pytest.mark.parametrize("slug,year", registry_systems())
def test_registry_systems_on_the_fixture(calc, slug, year):
    df = fixture_frame()
    assert_same(*both(calc, df, make_system(slug, year)), where=f"{slug} {year}")


@pytest.mark.parametrize("name", sorted(CUSTOM))
def test_custom_systems_on_the_fixture(calc, name):
    assert_same(*both(calc, fixture_frame(), CUSTOM[name]), where=name)


@pytest.mark.parametrize("opts", [dict(care=False), dict(rent=False), dict(itemized=False), dict(cg=False),
                                  dict(exemptions=False), dict(care=False, rent=False, itemized=False, cg=False,
                                                               exemptions=False)])
def test_missing_optional_columns(calc, opts):
    assert_same(*both(calc, fixture_frame(**opts), CUSTOM["statute-9.0"]), where=str(opts))
    assert_same(*both(calc, fixture_frame(**opts), TaxSystemRegistry.get_sb3125_cd2_system(2027)), where=str(opts))


def test_the_simulators_frames_use_their_own_columns(calc):
    """``care_children`` and ``renter_exemptions`` (what the simulator's population carries) win over the
    unit-level columns, as in Python."""
    df = fixture_frame(care=False, rent=False)
    rng = np.random.default_rng(3)
    df["care_children"] = rng.choice([0.0, 1.0, 1.5, 2.0, 3.0, np.nan], len(df))
    df["care_earned"] = rng.choice([0.0, 4_000.0, 90_000.0, np.nan], len(df))
    df["renter_exemptions"] = rng.choice([0.0, 1.0, 2.0, 4.0], len(df))
    assert_same(*both(calc, df, TaxSystemRegistry.get_sb3125_cd2_system(2027)))
    assert_same(*both(calc, df, make_system("hb2306_hd1", 2027)))


def test_dependents_and_exemptions_that_are_nan(calc):
    df = fixture_frame()
    df.loc[::5, "num_dependents"] = np.nan
    df.loc[2::9, "num_exemptions"] = np.nan
    py, rs = both(calc, df, TaxSystemRegistry.get_act46_system(2027))
    assert_same(py, rs)
    nan_ex = df["num_exemptions"].isna().to_numpy()
    assert (rs["before_credits"][nan_ex] == 0).all() and (rs["credits"][nan_ex] == 0).all()
    nan_dep = df["num_dependents"].isna().to_numpy()
    assert (rs["credits"][nan_dep] == 0).all()


def test_a_nan_itemized_deduction_raises_the_same_error(calc):
    df = fixture_frame()
    df.loc[3, "hi_itemized_deduction"] = np.nan
    py, rs = both(calc, df, TaxSystemRegistry.get_act46_system(2027))
    assert isinstance(py, ValueError) and "hi_itemized_deduction is NaN" in str(py)
    assert_same(py, rs)


def test_an_unknown_filing_status_raises_the_same_error(calc):
    df = fixture_frame()
    df.loc[3, "filing_status"] = "widget"
    assert_same(*both(calc, df, TaxSystemRegistry.get_act46_system(2027)))


def test_non_finite_income_takes_the_scalar_credit_rows(calc):
    df = fixture_frame()
    df.loc[0, "income"] = np.nan
    df.loc[1, "income"] = np.inf
    df.loc[2, "income"] = -np.inf
    df.loc[3, "num_dependents"] = 2.0
    df.loc[3, "income"] = np.nan
    df.loc[4, "synthetic_cg_share"] = np.inf
    for cfg in (TaxSystemRegistry.get_act46_system(2027), CUSTOM["statute-9.0"], make_system("sb3125_sd1", 2027)):
        assert_same(*both(calc, df, cfg))


def test_empty_frame(calc):
    df = fixture_frame().iloc[:0]
    assert_same(*both(calc, df, TaxSystemRegistry.get_act46_system(2027)))


def test_one_extraction_serves_every_system(calc):
    df = fixture_frame()
    arrays = rust_taxcalc.extract(df)
    for slug, year in (("act46", 2027), ("sb3125_cd2", 2027), ("hb2306_hd1", 2027)):
        assert_same(*both(calc, df, make_system(slug, year), arrays=arrays), where=slug)
    assert_same(*both(calc, df, CUSTOM["statute-14.0"], arrays=arrays))


def test_the_renters_exemptions_are_the_credits_own(calc):
    """``renter_exemptions_for_frame`` is what ``renters_credit_for_frame`` multiplies, on either branch."""
    from tax_modeler.credits.hi_renters import (
        FALLBACK_TAKEUP,
        hawaii_renters_credit_parameters,
        renter_exemptions_for_frame,
        renters_credit_for_frame,
    )
    p = hawaii_renters_credit_parameters()
    for df in (fixture_frame(), fixture_frame(rent=False), fixture_frame(rent=False).assign(
            renter_exemptions=lambda d: d["num_dependents"] + 1)):
        agi = df["income"].to_numpy()
        rex = renter_exemptions_for_frame(df, filing_status=df["filing_status"].to_numpy())
        want = np.where(agi < p.income_limit, p.per_exemption_amount * rex, 0.0) * FALLBACK_TAKEUP
        got = renters_credit_for_frame(df, agi, filing_status=df["filing_status"].to_numpy())
        assert np.array_equal(want.view(np.uint64), got.view(np.uint64))


# ------------------------------------------------------------------------------------------------------- fuzz

def _floats(specials):
    return st.one_of(st.sampled_from(specials), st.floats(allow_nan=False, allow_infinity=False, width=64,
                                                        min_value=-1e9, max_value=1e9))


INCOME = _floats([0.0, -0.0, np.nan, np.inf, -np.inf, 1e15, 25_000.0, 30_000.0, 50_000.0, 100_000.0, 200_000.0,
                  300_000.0, 24_000.0])
COUNT = st.one_of(st.sampled_from([0.0, 1.0, 2.0, 3.0, 1.5, 2.7, -1.0, np.nan, 40.0]),
                  st.floats(min_value=0, max_value=12, allow_nan=False))
SHARE = st.sampled_from([0.0, -0.0, 0.1, 0.5, 1.0, 1.7, np.nan, -0.2])


@st.composite
def frames(draw):
    n = draw(st.integers(1, 30))
    col = lambda s: draw(st.lists(s, min_size=n, max_size=n))   # noqa: E731
    df = pd.DataFrame({"filing_status": col(st.sampled_from(STATUSES)), "income": col(INCOME),
                       "num_dependents": col(COUNT)})
    if draw(st.booleans()):
        df["num_exemptions"] = col(COUNT)
    if draw(st.booleans()):
        df["hi_itemized_deduction"] = col(st.one_of(st.sampled_from([0.0, -0.0, 1e5, 1e12, -5.0]),
                                                    st.floats(0, 1e6, allow_nan=False)))
    if draw(st.booleans()):
        df["synthetic_cg_share"] = col(SHARE)
    if draw(st.booleans()):
        df["care_children"] = col(COUNT)
    if draw(st.booleans()):
        df["care_earned"] = col(_floats([0.0, -0.0, np.nan, np.inf, 5_000.0, -3.0]))
    if draw(st.booleans()):
        df["renter_exemptions"] = col(COUNT)
    elif draw(st.booleans()):
        df["tenure"] = col(st.sampled_from(["renter", "owner"]))
        df["annual_rent"] = col(st.sampled_from([np.nan, 0.0, 1_000.0, 1_000.01, 20_000.0]))
        df["primary_agep"] = col(st.sampled_from([np.nan, 30.0, 65.0]))
    return df


SYSTEM_POOL = [pytest.param(make_system(s, y), id=f"{s}-{y}") for s, y in
               (("act46", 2027), ("sb3125_cd2", 2027), ("sb3125_cd2", 2029), ("sb3125_sd1", 2028),
                ("hb2306_hd1", 2028), ("millionaire_tax", 2027), ("ty2017", 2018))]
SYSTEM_POOL += [pytest.param(v, id=k) for k, v in CUSTOM.items()]


@pytest.mark.parametrize("cfg", SYSTEM_POOL)
@settings(max_examples=max(20, N_EXAMPLES // 5), deadline=None, suppress_health_check=list(HealthCheck))
@given(df=frames())
def test_generated_units(calc, cfg, df):
    assert_same(*both(calc, df, cfg))


@settings(max_examples=N_EXAMPLES, deadline=None, suppress_health_check=list(HealthCheck))
@given(df=frames(), pick=st.integers(0, len(SYSTEM_POOL) - 1))
def test_generated_units_any_system(calc, df, pick):
    assert_same(*both(calc, df, SYSTEM_POOL[pick].values[0]))


# ------------------------------------------------------------------------------------------------------- full population

CALIBRATED = REPO / "data" / "artifacts" / "sb3125_calibrated_base.pkl"


def reform_systems(year):
    out = []
    for f in sorted(glob.glob(str(REPO / "reforms" / "*.yaml")) + glob.glob(str(REPO / "reforms" / "examples" / "*.yaml"))):
        r = Reform.from_yaml(f)
        if r.changes_taxes:
            out.append((Path(f).stem, r.tax_system_factory(year)))
    return out


@pytest.mark.skipif(not CALIBRATED.exists(), reason="needs data/artifacts/sb3125_calibrated_base.pkl")
@pytest.mark.parametrize("year", [2027, 2028, 2029, 2030, 2031])
def test_full_population_every_system(calc, year):
    """The calibrated population projected to ``year`` (MID assumptions, with and without the gains anchor), every
    registry system the year supports and every reform file's system: identical per-unit arrays, so identical sums."""
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        from _forecast_common import open_calibrated
    finally:
        sys.path.pop(0)
    from tax_modeler.scenarios.act24_population import MID_ALPHA, MID_TOP_PREMIUM

    base = open_calibrated()
    units, _ = base.units(alpha=MID_ALPHA, top_premium=MID_TOP_PREMIUM)
    gf = base.gains_factors(years=[year], alpha=MID_ALPHA, top_premium=MID_TOP_PREMIUM)[year]
    checked = 0
    for gains in (None, gf):
        pop = base.projected(units, year=year, top_premium=MID_TOP_PREMIUM, gains_factors=gains)
        arrays = rust_taxcalc.extract(pop)
        w = pop["weight"].to_numpy(dtype=float)
        systems = [(s.slug, s.system_for(year)) for s in list_scenarios() if s.supports_year(year)]
        systems += reform_systems(year)
        for name, cfg in systems:
            py, rs = both(calc, pop, cfg, arrays=arrays)
            assert_same(py, rs, where=f"{name} {year} gains={'anchored' if gains else 'raw'}")
            if not isinstance(py, Exception):
                for k in OUT:   # the weighted $M sums, as calculate_revenue_vectorized takes them
                    assert float(np.sum(py[k] * w)) / 1e6 == float(np.sum(rs[k] * w)) / 1e6
                checked += 1
    assert checked >= 12


# ------------------------------------------------------------------------------------------------------- golden

def test_the_goldens_households_score_the_same(calc, monkeypatch):
    """``tests/simulator/golden.json.gz`` holds the Python kernel's per-household results (and the JS kernel's
    expected values); the Rust kernel regenerates them."""
    import gzip
    import json

    from tax_modeler.simulator.golden import _households

    committed = json.loads(gzip.open(REPO / "tests" / "simulator" / "golden.json.gz").read())
    monkeypatch.setenv("CF_TAX_ENGINE", "rust")
    households, systems = _households(calc)
    assert (households, systems) == (committed["households"], committed["household_systems"])


RUNS_POP = REPO / "runs" / "tax_simulator" / "population.npz"


@pytest.mark.skipif(not RUNS_POP.exists(), reason="needs runs/tax_simulator (the simulator population)")
def test_the_goldens_cases_and_unit_samples_are_engine_independent(monkeypatch, tmp_path):
    """The simulator's whole golden file, regenerated on the local population by each engine: byte-identical."""
    import gzip

    sys.path.insert(0, str(REPO / "scripts"))
    try:
        import build_simulator_population as bsp
    finally:
        sys.path.pop(0)
    from tax_modeler.simulator.credits import load_credit_table
    from tax_modeler.simulator.golden import write_golden
    from tax_modeler.simulator.population import Population

    pop = Population.load(bsp.OUT)
    table = load_credit_table(bsp.RUNS_DIR / "working_family_credits", pop.years)
    blobs = {}
    for engine in ("python", "rust"):
        monkeypatch.setenv("CF_TAX_ENGINE", engine)
        write_golden(pop, tmp_path / f"{engine}.json.gz", credit_table=table, n_random=3, n_random_cg=1)
        blobs[engine] = gzip.open(tmp_path / f"{engine}.json.gz").read()
    assert blobs["python"] == blobs["rust"]


# ------------------------------------------------------------------------------------------------------- the switch

def test_default_engine_is_rust(monkeypatch):
    monkeypatch.delenv("CF_TAX_ENGINE", raising=False)
    assert rust_taxcalc.requested_engine() == rust_taxcalc.resolve_engine() == "rust"


@pytest.mark.parametrize("value,engine", [("python", "python"), ("RUST", "rust"), (" rust ", "rust"), ("", "rust")])
def test_engine_values(monkeypatch, value, engine):
    monkeypatch.setenv("CF_TAX_ENGINE", value)
    assert rust_taxcalc.resolve_engine() == engine


def test_unknown_engine_is_an_error(monkeypatch):
    monkeypatch.setenv("CF_TAX_ENGINE", "cuda")
    with pytest.raises(ValueError, match="CF_TAX_ENGINE"):
        rust_taxcalc.requested_engine()


def test_a_missing_extension_runs_python_with_one_warning(calc, monkeypatch, caplog):
    monkeypatch.setenv("CF_TAX_ENGINE", "rust")
    monkeypatch.setattr(rust_taxcalc, "extension", lambda: None)
    monkeypatch.setattr(rust_taxcalc, "_warned", set())
    cfg, df = TaxSystemRegistry.get_act46_system(2027), fixture_frame()
    with caplog.at_level(logging.WARNING, logger=rust_taxcalc.logger.name):
        out = [calc.unit_liabilities(df, cfg) for _ in range(3)]
    assert len([r for r in caplog.records if "CF_TAX_ENGINE=rust" in r.getMessage()]) == 1
    assert_same(calc._unit_liabilities_python(df, cfg), out[0])
    assert_same(out[0], out[2])


def test_the_switch_picks_the_kernel(calc, monkeypatch):
    """By default and with rust asked for the extension's function runs; with python it does not."""
    import units_rs

    calls = []
    real = units_rs.unit_liabilities
    monkeypatch.setattr(units_rs, "unit_liabilities", lambda *a: calls.append(1) or real(*a))
    cfg, df = TaxSystemRegistry.get_act46_system(2027), fixture_frame()
    monkeypatch.setenv("CF_TAX_ENGINE", "python")
    calc.unit_liabilities(df, cfg)
    assert not calls
    monkeypatch.setenv("CF_TAX_ENGINE", "rust")
    calc.unit_liabilities(df, cfg)
    assert calls == [1]
    monkeypatch.delenv("CF_TAX_ENGINE")
    calc.unit_liabilities(df, cfg)
    assert calls == [1, 1]


def test_non_string_statuses_stay_on_python(calc, monkeypatch):
    monkeypatch.setenv("CF_TAX_ENGINE", "rust")
    df = fixture_frame()
    df["filing_status"] = df["filing_status"].astype(object)
    df.loc[0, "filing_status"] = None
    assert rust_taxcalc.extract(df) is None
    py = run_or_error(lambda: calc._unit_liabilities_python(df, TaxSystemRegistry.get_act46_system(2027)))
    rs = run_or_error(lambda: calc.unit_liabilities(df, TaxSystemRegistry.get_act46_system(2027)))
    assert_same(py, rs)


def run_or_error(fn):
    try:
        return fn()
    except Exception as e:
        return e
