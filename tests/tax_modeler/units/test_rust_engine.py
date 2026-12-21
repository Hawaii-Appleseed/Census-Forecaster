"""The Rust tax-unit engine (``packages/units_rs``) gives the Python engine's units, exactly.

Parity is checked on the 50-household synthetic fixture, on generated households (hypothesis: couples, subfamilies,
separate-filer candidates, NaNs, missing columns, replicate weights), and, where the PUMS is present, on all of
Hawaii 5-year. "Exactly" means ``DataFrame.equals``, the same columns, dtypes and index, the same bytes in every
numeric column and the same ``repr`` in every object column.

The ``units_rs`` extension is optional: without it this file is not collected, unless ``CF_REQUIRE_RUST=1`` (the rust
CI job), when its absence is an import error (``tests/tax_modeler/conftest.py``). ``CF_FUZZ_EXAMPLES`` sets the number
of generated datasets (default 150; use thousands for a long run). The switch and fallbacks, which need no extension,
are in ``test_units_engine_switch.py``.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import units_rs
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from tax_modeler.units.constructor import TaxUnitConstructor

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
PUMS_5YR = Path(__file__).resolve().parents[3] / "packages" / "data" / "raw" / "pums_2020_2024"
N_EXAMPLES = int(os.environ.get("CF_FUZZ_EXAMPLES", "150"))


# --------------------------------------------------------------------------- comparison

def build(person_df, hh_df, engine, monkeypatch, *, parallel=False, num_processes=1, **kw):
    monkeypatch.setenv("CF_UNITS_ENGINE", engine)
    ctor = TaxUnitConstructor(person_df.copy(), hh_df.copy(), progress_bar=False, num_processes=num_processes,
                              **{"use_soi_calibration": False, **kw})
    units = ctor.create_rule_based_units(parallel=parallel)
    assert ctor.engine_used == engine, f"asked for {engine}, ran {ctor.engine_used}"
    return units, ctor


def frame_diffs(a: pd.DataFrame, b: pd.DataFrame) -> list[str]:
    """What differs between two unit frames, strictly (empty: identical)."""
    diffs = []
    if list(a.columns) != list(b.columns):
        diffs.append(f"columns {list(a.columns)} != {list(b.columns)}")
        return diffs
    if len(a) != len(b):
        return [f"{len(a)} units != {len(b)} units"]
    if not a.index.equals(b.index):
        diffs.append("index")
    for c in a.columns:
        x, y = a[c], b[c]
        if x.dtype != y.dtype:
            diffs.append(f"{c}: dtype {x.dtype} != {y.dtype}")
        elif x.dtype == object or pd.api.types.is_string_dtype(x) or isinstance(x.dtype, pd.CategoricalDtype):
            rx, ry = x.astype(object).map(repr).tolist(), y.astype(object).map(repr).tolist()
            bad = [i for i, (p, q) in enumerate(zip(rx, ry, strict=True)) if p != q]
            if bad:
                diffs.append(f"{c}: {len(bad)} differ, first row {bad[0]}: {rx[bad[0]]} != {ry[bad[0]]}")
        else:
            xs, ys = x.to_numpy(), y.to_numpy()
            if xs.tobytes() != ys.tobytes():
                width = f"u{xs.dtype.itemsize}"
                bad = np.flatnonzero(xs.view(width) != ys.view(width))
                diffs.append(f"{c}: {len(bad)} values differ, first row {bad[0]}: {xs[bad[0]]!r} != {ys[bad[0]]!r}")
    if not diffs and not a.equals(b):
        diffs.append("DataFrame.equals is False")
    return diffs


def summary(ctor) -> dict:
    drop = {"processing_time_seconds", "units_per_second"}
    return {k: v for k, v in ctor.validation_summary.items() if k not in drop}


def assert_same(person_df, hh_df, monkeypatch, **kw):
    a, ca = build(person_df, hh_df, "python", monkeypatch, **kw)
    b, cb = build(person_df, hh_df, "rust", monkeypatch, **kw)
    diffs = frame_diffs(a, b)
    if diffs:
        pytest.fail("rust units differ from python units:\n  " + "\n  ".join(diffs))
    assert summary(ca) == summary(cb)
    return a


# --------------------------------------------------------------------------- the fixture and the full file

def test_fixture_units_are_identical(monkeypatch):
    p = pd.read_parquet(FIXTURES / "synthetic_pums_persons.parquet")
    h = pd.read_parquet(FIXTURES / "synthetic_pums_households.parquet")
    assert len(assert_same(p, h, monkeypatch)) > 0


def test_fixture_units_are_identical_with_soi_calibration(monkeypatch):
    p = pd.read_parquet(FIXTURES / "synthetic_pums_persons.parquet")
    h = pd.read_parquet(FIXTURES / "synthetic_pums_households.parquet")
    assert len(assert_same(p, h, monkeypatch, use_soi_calibration=True)) > 0


def test_fixture_units_are_identical_on_many_threads(monkeypatch):
    p = pd.read_parquet(FIXTURES / "synthetic_pums_persons.parquet")
    h = pd.read_parquet(FIXTURES / "synthetic_pums_households.parquet")
    a, _ = build(p, h, "python", monkeypatch)
    b, _ = build(p, h, "rust", monkeypatch, parallel=True, num_processes=4)
    assert frame_diffs(a, b) == []


class _Env:
    """``monkeypatch.setenv`` for a child process, which needs no undo."""

    @staticmethod
    def setenv(name, value):
        os.environ[name] = value


def _in_child(func: str, *args) -> list[str]:
    """Run ``func(*args)`` of this module in a fresh interpreter and return the diffs it reports. The full-file
    builds hold gigabytes that a long pytest process would keep, and the chain steps the headline test starts later
    in the same run size their worker pools by the memory that is free."""
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); import test_rust_engine as T; "
            "print('RESULT' + json.dumps(getattr(T, sys.argv[2])(*map(int, sys.argv[3:]))))")
    done = subprocess.run([sys.executable, "-c", code, str(Path(__file__).parent), func, *map(str, args)],
                          capture_output=True, text=True, timeout=900, env={**os.environ, "CF_MAX_WORKERS": "1"})
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.rsplit("RESULT", 1)[1])


def hawaii_5yr_diffs() -> list[str]:
    from tax_modeler.base import build_raw_units
    from tax_modeler.loaders.pums_loader import PUMSDataLoader

    person_df, hh_df = PUMSDataLoader(data_dir=PUMS_5YR).load_data(state="15", pums_type="5yr")
    os.environ["CF_UNITS_ENGINE"] = "python"
    a = build_raw_units(person_df, hh_df)
    os.environ["CF_UNITS_ENGINE"] = "rust"
    b = build_raw_units(person_df, hh_df)
    return frame_diffs(a, b) if len(a) > 30_000 else [f"only {len(a)} units"]


@pytest.mark.skipif(not PUMS_5YR.exists(), reason="Hawaii 5-year PUMS is not committed")
def test_hawaii_5yr_units_are_identical():
    """Every unit of the real file: the check that matters most, and the slowest (about 15 s)."""
    assert _in_child("hawaii_5yr_diffs") == []


def _mutated_pums(seed: int, n_households: int):
    """Real Hawaii households with random cells knocked about: relationships, marital status, ages (some NaN or
    infinite), school, subfamily and disability codes, incomes (scaled, negated, NaN), weights. Real family
    structures, so the claimant rules see grandchildren, subfamilies and couples the generator above rarely builds."""
    from tax_modeler.loaders.pums_loader import PUMSDataLoader

    p, h = PUMSDataLoader(data_dir=PUMS_5YR).load_data(state="15", pums_type="5yr")
    rng = np.random.default_rng(seed)
    keep = rng.choice(h["SERIALNO"].to_numpy(), size=n_households, replace=False)
    p = p[p["SERIALNO"].isin(keep)].reset_index(drop=True)
    h = h[h["SERIALNO"].isin(keep)].reset_index(drop=True)
    frac = float(rng.choice([0.01, 0.03, 0.08]))

    def hit(col, f, values=None, fn=None):
        m = rng.random(len(p)) < f
        p.loc[m, col] = fn(p.loc[m, col].to_numpy()) if fn is not None else rng.choice(values, int(m.sum()))

    hit("RELSHIPP", frac, list(range(20, 39)))
    hit("MAR", frac, [1, 2, 3, 4, 5, np.nan])
    hit("AGEP", frac, fn=lambda a: np.clip(a + rng.integers(-25, 26, len(a)), 0, 99))
    hit("AGEP", frac / 8, [np.nan, np.inf])
    for col, values in (("SEX", [1, 2]), ("CIT", [1, 2, 3, 4, 5]), ("SCH", [np.nan, 1, 2, 3]),
                        ("SCHL", [np.nan, 3, 15, 16, 20]), ("DIS", [1, 2]), ("SFN", [np.nan, 1, 2]),
                        ("SFR", [np.nan, 1, 2, 3, 4, 5, 6])):
        hit(col, frac, values)
    for col in ("PINCP", "WAGP", "SEMP", "RETP", "SSP", "OIP", "INTP"):
        hit(col, frac, fn=lambda a: a * rng.choice([0, 1, 2, 8, 40, -1], len(a)))
        hit(col, frac / 8, [np.nan])
    hit("ADJINC", frac / 3, [1.0, 0.0, 1_184_371.0, np.nan])
    hit("PWGTP", frac / 3, fn=lambda a: a * 0)
    m = rng.random(len(h)) < frac / 2
    h.loc[m, "WGTP"] = rng.choice([0, -2, 1, 50], int(m.sum()))
    link = str(rng.choice(["sfn", "sfn", "sfn+rule_nearest", "rule_low", "rule_nearest", "rule_high"]))
    return p, h, link


def mutated_hawaii_diffs(seed: int) -> list[str]:
    p, h, link = _mutated_pums(seed, 1500)
    env = _Env()
    a, ca = build(p, h, "python", env, parent_link=link)
    b, cb = build(p, h, "rust", env, parent_link=link, parallel=True, num_processes=3)
    diffs = frame_diffs(a, b)
    ignore = {"num_processes"}
    if {k: v for k, v in summary(ca).items() if k not in ignore} != {k: v for k, v in summary(cb).items() if k not in ignore}:
        diffs.append("validation_summary differs")
    return diffs


@pytest.mark.skipif(not PUMS_5YR.exists(), reason="Hawaii 5-year PUMS is not committed")
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_mutated_hawaii_households_give_identical_units(seed):
    assert _in_child("mutated_hawaii_diffs", seed) == []


# --------------------------------------------------------------------------- the random draw

@given(st.integers(min_value=0, max_value=2**32 - 1))
def test_mt19937_matches_cpythons_random(seed):
    random.seed(seed)
    assert units_rs.mt_random(seed) == random.random()


# --------------------------------------------------------------------------- generated households

NAN = float("nan")


def _weighted(items):
    return st.sampled_from([x for x, w in items for _ in range(w)])


@st.composite
def person_row(draw, order, rel, couple_with=None):
    adult = draw(st.booleans()) if rel in (None, 36, 34, 33) else rel not in (25, 26, 27, 30, 35)
    odd_age = draw(_weighted([(None, 30), (NAN, 1), (float("inf"), 1)]))
    age = odd_age if odd_age is not None else draw(st.integers(18, 95) if adult else st.integers(0, 25))
    if odd_age is None and draw(st.integers(0, 9)) == 0:
        age = draw(st.integers(0, 99))
    income = st.sampled_from([0.0, -0.0, -3000.0, 800.0, 4299.0, 4300.0, 4301.0, 12000.0, 26000.0, 51000.0, 75000.0,
                              99000.0, 101000.0, 160000.0, 260000.0, 420000.0, 610000.0, 900000.0] * 4
                             + [NAN, float("inf")])
    pincp = draw(income)
    comps = {c: draw(income if draw(st.integers(0, 3)) == 0 else st.sampled_from([0.0, 0.0, 0.0, 5000.0]))
             for c in ("WAGP", "SEMP", "INTP", "DIV", "RETP", "SSP", "SSIP", "PAP", "OIP")}
    return {
        "SPORDER": float(order),
        "AGEP": age,
        "SEX": draw(st.sampled_from([1, 2, 2, 1, NAN])),
        "MAR": draw(_weighted([(1, 4), (2, 1), (3, 1), (4, 1), (5, 3), (NAN, 1)])) if couple_with is None else 1,
        "RELSHIPP": float(rel) if rel is not None else draw(st.sampled_from(list(range(20, 39)) + [NAN])),
        "CIT": draw(_weighted([(1, 6), (2, 1), (4, 2), (5, 2), (NAN, 1)])),
        "PINCP": pincp,
        "ADJINC": draw(_weighted([(1_000_000, 3), (1_184_371, 3), (1.0, 2), (0.0, 1), (1.5, 1), (3_000_000, 1), (NAN, 1)])),
        "SCH": draw(_weighted([(NAN, 2), (1, 2), (2, 2), (3, 1)])),
        "SCHL": draw(_weighted([(NAN, 1), (1, 1), (15, 2), (16, 2), (19, 1), (21, 1)])),
        "DIS": draw(st.sampled_from([1, 2, 2, 2, NAN])),
        "SFN": draw(_weighted([(NAN, 4), (1, 2), (2, 1)])),
        "SFR": draw(_weighted([(NAN, 3), (1, 1), (2, 2), (3, 2), (4, 2), (5, 2), (6, 2)])),
        "PWGTP": draw(st.integers(1, 400)),
        **comps,
    }


@st.composite
def household_rows(draw):
    n = draw(_weighted([(1, 3), (2, 4), (3, 4), (4, 3), (5, 2), (6, 1), (11, 1)]))
    shape = draw(st.sampled_from(["couple", "couple", "single_parent", "multigen", "mess", "mess"]))
    rels = {"couple": [20, 21, 25, 25, 26, 27, 30, 28, 29, 35, 31],
            "single_parent": [20, 25, 25, 26, 35, 30, 28, 29, 32, 33, 36],
            "multigen": [20, 29, 25, 32, 30, 30, 21, 31, 28, 33, 36],
            "mess": [None] * 11}[shape]
    rows = []
    for i in range(n):
        rel = rels[i] if i < len(rels) else None
        rows.append(draw(person_row(i + 1, rel, couple_with=0 if rel == 21 else None)))
    if shape in ("couple", "multigen") and n >= 2 and draw(_weighted([(True, 4), (False, 1)])):
        rows[0]["MAR"] = rows[1]["MAR"] = 1.0
    if shape in ("single_parent", "multigen") and draw(_weighted([(True, 4), (False, 1)])):
        rows[0]["MAR"] = draw(st.sampled_from([2.0, 3.0, 4.0, 5.0]))
        rows[0]["AGEP"] = draw(st.integers(22, 60))
        rows[0]["PINCP"] = draw(st.sampled_from([0.0, 18000.0, 52000.0, 95000.0]))
    if shape == "couple" and n >= 2 and draw(st.booleans()):  # high earners: separate-filer draws
        rows[0]["PINCP"] = draw(st.sampled_from([95000.0, 260000.0, 420000.0, 610000.0]))
        rows[1]["PINCP"] = draw(st.sampled_from([0.0, 2000.0, 9000.0, 260000.0, 610000.0]))
        rows[0]["AGEP"], rows[1]["AGEP"] = draw(st.integers(20, 70)), draw(st.integers(20, 70))
        rows[0]["MAR"] = rows[1]["MAR"] = 1.0
    return rows


@st.composite
def datasets(draw):
    households = draw(st.lists(household_rows(), min_size=1, max_size=5))
    persons = []
    hh_rows = []
    for k, rows in enumerate(households):
        serial = draw(st.sampled_from([f"H{k:03d}", f"2020HU{k:07d}", f"{k}HU"]))
        serial = f"{serial}-{k}"
        for r in rows:
            persons.append({"SERIALNO": serial, **r})
        w = draw(_weighted([(0, 1), (-5, 1), (NAN, 1), (1, 1), (25, 4), (130, 4), (400, 2)]))
        rec = {"SERIALNO": serial, "WGTP": float(w), "PUMA": draw(st.sampled_from(["00100", "00301", "00302"])),
               "HINCP": 50000.0}
        hh_rows.append(rec)
    person_df = pd.DataFrame(persons)
    hh_df = pd.DataFrame(hh_rows)
    options = {
        "replicates": draw(st.sampled_from(["none", "full", "full", "subset", "gappy"])),
        "drop": draw(st.lists(st.sampled_from(["SFN", "SFR", "SCH", "SCHL", "DIS", "CIT", "PINCP", "ADJINC", "DIV",
                                               "PWGTP", "WAGP", "SSIP"]), max_size=3, unique=True)),
        "int_columns": draw(st.booleans()),
        "sporder": draw(st.sampled_from(["float", "float", "int", "str"])),
        "link": draw(st.sampled_from(["sfn", "sfn", "sfn+rule_nearest", "rule_low", "rule_nearest", "rule_high"])),
        "puma10": draw(st.booleans()),
    }
    seed = draw(st.integers(0, 2**31))
    return person_df, hh_df, options, seed


def prepare(person_df, hh_df, options, seed):
    """The frames as the constructor wants them: replicate columns, dropped columns, dtypes, person ids."""
    rng = np.random.default_rng(seed)
    p, h = person_df.copy(), hh_df.copy()
    reps = {"none": [], "full": list(range(1, 81)), "subset": list(range(1, 6)), "gappy": [2, 3, 5, 9, 40, 80]}
    for r in reps[options["replicates"]]:
        p[f"PWGTP{r}"] = rng.integers(0, 500, len(p))
        h[f"WGTP{r}"] = rng.integers(0, 500, len(h))
    if options["replicates"] == "gappy":  # persons keep only some of their replicate columns
        p = p.drop(columns=[f"PWGTP{r}" for r in (3, 40)])
    p = p.drop(columns=[c for c in options["drop"] if c in p.columns])
    if options["int_columns"]:
        for c in p.columns:
            if c in ("SERIALNO", "SPORDER"):
                continue
            col = p[c]
            if pd.api.types.is_float_dtype(col) and np.isfinite(col).all() and (col == col.round()).all():
                p[c] = col.astype("int64")
    if options["sporder"] == "int":
        p["SPORDER"] = p["SPORDER"].astype("int64")
    elif options["sporder"] == "str":
        p["SPORDER"] = p["SPORDER"].astype("int64").astype(str)
    if options["puma10"]:
        h["PUMA10"] = h["PUMA"]
    return p, h


@settings(max_examples=N_EXAMPLES, deadline=None, suppress_health_check=list(HealthCheck))
@given(datasets())
def test_generated_households_give_identical_units(data):
    person_df, hh_df, options, seed = data
    p, h = prepare(person_df, hh_df, options, seed)
    with pytest.MonkeyPatch.context() as mp:
        assert_same(p, h, mp, parent_link=options["link"])
